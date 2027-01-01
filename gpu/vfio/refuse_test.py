#!/usr/bin/env python3
"""refuse_test.py --server SERVER --gpu TIE_GPU [--moe MOE.gguf]

A model the GPU engine cannot run here is a stop that can be seen, without a GPU (TIE_GPU: scripts/gpu/vfio.sh
null; one 1 GiB hugepage and root). Per case the engine alone, then the Go server in front of it:

  refused   the engine exits 78 and its last line says why; the server exits 1, without starting the engine
            again, and its last line has the engine's
  switch    TIE_EXACT=1 is the switch to exact mode in the GPU container (TIE_ENGINE_DEFAULT_MODE=fast, as its image has it):
            alone, beside TIE_ENGINE_ARGS=--exact, and for the engine by itself; beside --fast it is a stop
  memory    a GPU with too little memory left, whichever allocation fails (the null family's memory made smaller in
            a copy of the program): the engine says how much was missing, not that a kernel is, and does not exit
            78: memory that another program holds may come free, so the server goes on trying
  other     any other failure (a model file that is not there): another status, and the server goes on trying
  full      an answer ends when the context is full, whatever max_tokens says (finish_reason length, as with the CPU
            engine: context - prompt + 1 tokens), max_tokens above the context included, whole and streamed; a prompt
            longer than the context is a 400, and max_tokens above 8,192. --cpu ENGINE: the same requests to the CPU
            engine, the same counts

The models are small ones with random weights, written here: 96-wide heads, a file cut short, an architecture
without a graph program, tensor types the kernels do not read; Qwen3.8-27B's shape, which no card has run; with --moe a
mixture of experts asked for exact mode.
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from unittest import mock

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests", "exact", "gpu"), os.path.join(ROOT, "aarch64", "tests")]
import gen_fam_gguf  # noqa: E402
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from own_port import free_port                 # noqa: E402

REFUSED = 78


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True, type=os.path.abspath)
    ap.add_argument("--gpu", required=True, type=os.path.abspath)
    ap.add_argument("--moe", type=os.path.abspath)
    ap.add_argument("--cpu", type=os.path.abspath, help="the CPU engine (build/asm-llm)")
    a = ap.parse_args()
    bad = 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        def model(name, **kw):
            p = os.path.join(td, name)
            with open(p, "wb") as f:
                f.write(gen_fam_gguf.build(np.random.default_rng(7), **kw))
            return p
        h96 = model("heads96.gguf", arch="llama", heads=8, kv_heads=2, hd=96)
        good = model("heads128.gguf", arch="llama", heads=4, kv_heads=1)
        b = open(good, "rb").read()
        arch = os.path.join(td, "arch.gguf")
        with open(arch, "wb") as f:                     # (the same length: every offset stays)
            f.write(b.replace(b"llama", b"lxama"))
        cases = [("96-wide heads, fast", h96, "--fast", "attention heads"), ("96-wide heads, exact", h96, "--exact", "attention heads"),
                 ("an unknown architecture", arch, "--fast", "the architecture that the GGUF file names: lxama")]
        for what, n in (("in its last tensor", len(b) - 4096), ("half way", len(b) // 2)):
            for mode in ("--fast", "--exact"):
                p = os.path.join(td, "cut%d.gguf" % n)
                with open(p, "wb") as f:
                    f.write(b[:n])
                cases.append(("a file cut short %s, %s" % (what, mode[2:]), p, mode, "its data lies outside the file"))
        new = os.path.join(td, "q35-27b.gguf")          # Qwen3.8-27B's shape, which no card has run
        with open(new, "wb") as f:
            f.write(gen_fam_gguf.build_q35(np.random.default_rng(7), True))
        q3k, g = os.path.join(td, "q35-27b-q3k.gguf"), gen_fam_gguf.g       # the same with a type that no GPU row reads
        with open(q3k, "wb") as f, mock.patch.object(g, "T_Q4_K", g.T_Q3_K):
            f.write(gen_fam_gguf.build_q35(np.random.default_rng(7), True))
        ud = os.path.join(td, "q35-ud.gguf")            # and with a UD file's types
        with open(ud, "wb") as f:
            f.write(gen_fam_gguf.build_q35(np.random.default_rng(7), True, True))
        cases += [("Qwen3.8-27B's shape%s, %s" % (w, m[2:]), p, m, "has not run on this GPU yet")
                  for w, p in (("", new), (" in Q3_K", q3k), (" and a UD file's types", ud)) for m in ("--fast", "--exact")]
        import gen_moe_gguf                             # Qwen3-Next: the front end reads it, no graph program does
        nxt, G = os.path.join(td, "next.gguf"), gen_moe_gguf.G
        with open(nxt, "wb") as f:
            f.write(gen_moe_gguf.build(np.random.default_rng(7), open(os.path.join(G.HERE, "qwen3next_chat_template.jinja"), "rb").read(), nxt=True, shg=G.T_F16, vocab=G.vocabulary(np.random.default_rng(7), q35=False)))
        cases += [("Qwen3-Next, " + m[2:], nxt, m, "no graph program for this model's architecture") for m in ("--fast", "--exact")]
        if a.moe:
            cases.append(("experts, exact", a.moe, "--exact", "exact mode was asked for"))
        for name, path, mode, why in cases:
            r = subprocess.run([a.gpu, "-m", path, "-c", "auto", "-t", "1", mode, "--worker"], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=120)
            last = r.stderr.rstrip("\n").split("\n")[-1]
            check("%s: the engine exits %d" % (name, REFUSED), r.returncode == REFUSED and why in last, "%d: %s" % (r.returncode, last))
            env = dict(os.environ, TIE_LISTEN="127.0.0.1:0", TIE_NO_API_KEY="1", TIE_MODEL_PATH=path, TIE_ENGINE_PATH=a.gpu, TIE_ENGINE_ARGS=mode, TIE_CTX_LEN="auto",
                       TIE_SLOTS="1", TIE_WORKERS="1")
            r = subprocess.run([a.server], env=env, capture_output=True, text=True, timeout=120)
            end = r.stderr.rstrip("\n").split("\n")[-1]
            check("%s: the server exits 1 with the reason" % name, r.returncode == 1 and why in end and "restarting" not in r.stderr,
                  "%d: %s" % (r.returncode, end))
        def mode(env, argv):
            with open(os.path.join(td, "log"), "w+") as log:
                p = subprocess.Popen(argv, env=dict(os.environ, **env), stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
                for _ in range(300):
                    t = open(log.name, errors="replace").read()
                    if p.poll() is not None or "engine ready" in t or "tie-gpu: READY" in t:
                        break
                    time.sleep(0.1)
                p.stdin.close()
                if p.poll() is None and argv[0] == a.server:
                    p.terminate()
                rc = p.wait(30)
                t = open(log.name, errors="replace").read()
            return rc, "exact" if "exact mode (the CPU engines' bytes)" in t else "fast" if ", fast mode" in t else "none", t

        image = dict(TIE_LISTEN="127.0.0.1:0", TIE_NO_API_KEY="1", TIE_MODEL_PATH=good, TIE_ENGINE_PATH=a.gpu, TIE_ENGINE_DEFAULT_MODE="fast", TIE_CTX_LEN="auto", TIE_SLOTS="1", TIE_WORKERS="1")
        for name, env, want in (("nothing", {}, "fast"), ("TIE_EXACT=1", dict(TIE_EXACT="1"), "exact"), ("TIE_ENGINE_ARGS=--exact", dict(TIE_ENGINE_ARGS="--exact"), "exact"),
                                ("both", dict(TIE_EXACT="1", TIE_ENGINE_ARGS="--exact"), "exact"), ("TIE_ENGINE_ARGS=--fast", dict(TIE_ENGINE_ARGS="--fast"), "fast")):
            rc, got, t = mode(dict(image, **env), [a.server])
            check("the image with %s: %s mode" % (name, want), rc == 0 and got == want and 'msg="prompt mode" mode=%s ' % want in t, got)
        rc, got, t = mode(dict(image, TIE_EXACT="1", TIE_ENGINE_ARGS="--fast"), [a.server])
        check("the image with TIE_EXACT=1 and TIE_ENGINE_ARGS=--fast: a stop", rc == 1 and got == "none" and "leave one of them out" in t.rstrip().split("\n")[-1], str(rc))
        rc, got, t = mode(dict(image, TIE_ENGINE_DEFAULT_MODE=""), [a.server, "-exact"])
        check("the server with -exact and no TIE_ENGINE_DEFAULT_MODE: the engine runs in exact mode", rc == 0 and got == "exact" and 'msg="prompt mode" mode=exact ' in t, got)
        rc, got, t = mode(dict(TIE_EXACT="1"), [a.gpu, "-m", good, "-c", "auto", "-t", "1", "--worker"])
        check("tie-gpu alone with TIE_EXACT=1: exact mode", rc == 0 and got == "exact", got)
        for w, p in (("", new), (" and a UD file's types", ud)):
            rc, got, t = mode(dict(TIE_FAST="t"), [a.gpu, "-m", p, "-c", "auto", "-t", "1", "--worker"])
            check("Qwen3.8-27B's shape%s with TIE_FAST=t, for a test: fast mode" % w, rc == 0 and got == "fast", got)
        g, f32 = gen_fam_gguf.g, os.path.join(td, "q35-f32.gguf")
        kinds = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate", "ssm_out")
        with open(f32, "wb") as f:
            f.write(g.build35(np.random.default_rng(1), open(os.path.join(g.HERE, "qwen35_chat_template.jinja"), "rb").read(),
                              shape=(256, 512, 2, 2, 1, 256), rot=64, ab=g.T_F32,
                              mtypes=dict({n + ".weight": g.T_Q4_K for n in kinds}, **{"token_embd.weight": g.T_Q6_K})))
        rc, got, t = mode({}, [a.gpu, "-m", f32, "-c", "auto", "-t", "1", "--worker"])
        check("F32 ssm_alpha in a shape that has run: upstream's engine, as before",
              rc == 0 and "upstream's Qwen3.5 engine instead" in t and "tie-gpu: READY" in t, "%d: %s" % (rc, t.rstrip().split("\n")[-1]))
        with open(f32, "rb") as f:
            head = f.read(4096)
        own, ctx = struct.unpack_from("<I", head, head.index(b".context_length") + 19)[0], re.search(r"READY: vocabulary \d+, context (\d+)", t)
        check("... with a context of the file's own at most", ctx and own < 65536 and int(ctx[1]) == own, "%s of %d" % (ctx and ctx[1], own))
        for asked, says in ((own + 1, True), (65536, True), (own, False), (own - 1, False)):
            rc, got, t = mode({}, [a.gpu, "-m", f32, "-c", str(asked), "-t", "1", "--worker"])
            line = "tie-gpu: -c %d: the context is %d, the model file's own\n" % (asked, own)
            check("... and says so with -c %d: %s" % (asked, says), rc == 0 and (line in t) == says and ("tie-gpu: -c " in t) == says
                  and "context %d (the engine's" % min(asked, own) in t, t.rstrip().split("\n")[-1])
        prog = open(a.gpu, "rb").read()
        at = prog.find(b"NULLVRAM") + 8
        small = os.path.join(td, "tie-gpu")
        if at > 8:                                      # (the null family's: gpu/bm/null/family.asm)
            for mode_ in ("--fast", "--exact"):
                n, last, wrong, up = 0, None, [], False
                while not up and n < 1024:              # MiB: past the allocation that failed, until none does
                    with open(small, "wb") as f:
                        f.write(prog[:at] + struct.pack("<Q", n << 20) + prog[at + 8:])
                    os.chmod(small, 0o755)
                    r = subprocess.run([small, "-m", good, "-c", "auto", "-t", "1", mode_, "--worker"], stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=120)
                    up = "tie-gpu: READY" in r.stderr
                    m = re.search(r"^ops: out of GPU memory: (\d+) MiB asked for, with (\d+) MiB taken", r.stderr, re.M)
                    if not up and (not m or r.returncode in (0, REFUSED) or "no kernel" in r.stderr):
                        wrong.append("%d MiB: %d: %s" % (n, r.returncode, r.stderr.rstrip("\n").split("\n")[-1]))
                    last = m and m.group(0) or last
                    n = max(n + 1, int(m.group(1)) + int(m.group(2)) - 1) if m else n + 1
                check("too little GPU memory, %s: said at every allocation" % mode_[2:], up and last and not wrong,
                      "; ".join(wrong[:3]) or "%s; starts with %d MiB" % (last, n - 1))
            # -c N (TIE_CTX_LEN) reaches the engine: a context for as many, longer than its own choice too; without room for them, what fits
            long = os.path.join(td, "long.gguf")
            q = b.index(b".context_length") + len(b".context_length")
            with open(long, "wb") as f:
                f.write(b[:q + 4] + struct.pack("<I", 262144) + b[q + 8:])
            for mib, asked, want, line in (
                    (9000, "auto", 40960, "ops: context 40960; TIE_CTX_LEN can ask for up to 262144, at a lower speed\n"),
                    (9000, "100000", 100000, None), (9000, "262144", 262144, None), (9000, "3001", 3001, None),
                    (9000, "300000", 262144, "tie-gpu: -c 300000: the context is 262144, the model file's own\n"),
                    (1400, "262144", None, ", the most that fits into the GPU's free memory (262144 asked for)\n")):
                with open(small, "wb") as f:
                    f.write(prog[:at] + struct.pack("<Q", mib << 20) + prog[at + 8:])
                rc, got, t = mode({}, [small, "-m", long, "-c", asked, "-t", "1", "--exact", "--worker"])
                ctx = re.search(r"READY: vocabulary \d+, context (\d+)", t)
                ctx = ctx and int(ctx[1])
                check("-c %s with %d MiB free: %s" % (asked, mib, want or "less"), rc == 0 and (ctx == want if want else ctx and 2048 <= ctx < 262144)
                      and (line in t if line else "the most" not in t and "tie-gpu: -c" not in t),
                      "%s: %s" % (ctx, " / ".join(l for l in t.split("\n") if "context" in l)))
        env = dict(os.environ, TIE_LISTEN="127.0.0.1:0", TIE_NO_API_KEY="1", TIE_MODEL_PATH=os.path.join(td, "none.gguf"), TIE_ENGINE_PATH=a.gpu, TIE_ENGINE_ARGS="--fast",
                   TIE_CTX_LEN="auto", TIE_SLOTS="1", TIE_WORKERS="1")
        with open(os.path.join(td, "log"), "w+") as log:
            p = subprocess.Popen([a.server], env=env, stdout=log, stderr=log)
            time.sleep(3)
            up = p.poll() is None
            p.terminate()
            p.wait(30)
            log.seek(0)
            n = log.read().count("restarting engine")
        check("no model file: the server goes on trying", up and n >= 2, "%d restarts in 3 s" % n)

        def usage(engine, args, asks):
            port = free_port()
            env = dict(os.environ, TIE_LISTEN="127.0.0.1:%d" % port, TIE_NO_API_KEY="1", TIE_MODEL_PATH=good, TIE_ENGINE_PATH=engine, TIE_ENGINE_ARGS=args, TIE_CTX_LEN="512",
                       TIE_SLOTS="1", TIE_WORKERS="1")
            p = subprocess.Popen([a.server], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            out = []
            try:
                end = time.monotonic() + 30
                while time.monotonic() < end:
                    try:
                        urllib.request.urlopen("http://127.0.0.1:%d/readyz" % port, timeout=5)
                        break
                    except (urllib.error.URLError, OSError):
                        time.sleep(0.1)
                for text, n, stream in asks:
                    body = dict(messages=[dict(role="user", content=text)], max_tokens=n, temperature=0)
                    if stream:
                        body.update(stream=True, stream_options=dict(include_usage=True))
                    body = json.dumps(body).encode()
                    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, body, {"Content-Type": "application/json"})
                    try:
                        t = urllib.request.urlopen(r, timeout=60).read()
                        if stream:                      # the last event with a choice, the one with the usage, [DONE]
                            ev = [x[6:] for x in t.decode().split("\n") if x.startswith("data: ")]
                            js = [json.loads(x) for x in ev[:-1]]
                            if "error" in js[-1]:       # (the stream had begun: no status any more)
                                out.append(("stream", js[-1]["error"]["code"]))
                                continue
                            u = [x["usage"] for x in js if x.get("usage")][-1]
                            why = [x["choices"][0]["finish_reason"] for x in js if x.get("choices")][-1] if ev[-1] == "[DONE]" else "cut off"
                        else:
                            d = json.loads(t)
                            u, why = d["usage"], d["choices"][0]["finish_reason"]
                        out.append((u["prompt_tokens"], u["completion_tokens"], why))
                    except urllib.error.HTTPError as e:
                        out.append((e.code, json.loads(e.read())["error"]["code"]))
            finally:
                p.terminate()
                p.wait(30)
            return out
        asks = [("Hi", 512, False), ("Hi", 5, False), ("Hi there", 8192, False), ("Hi there", 8192, True), ("Hi", 5, True),
                ("Hi", 8193, False), ("abc " * 400, 5, False), ("abc " * 400, 8192, True)]
        for args in ("--fast", "--exact"):
            got = usage(a.gpu, args, asks)
            n, m = got[0][0], got[2][0]
            check("a full context ends the answer, %s" % args[2:], got == [
                (n, 513 - n, "length"), (n, 5, "length"), (m, 513 - m, "length"), (m, 513 - m, "length"), (n, 5, "length"),
                (400, "invalid_value"), (400, "context_length_exceeded"), ("stream", "context_length_exceeded")], str(got))
            if a.cpu:
                cpu = usage(a.cpu, args, asks)
                check("the CPU engine, %s: the same" % args[2:], cpu == got, str(cpu))
    print("refuse_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
