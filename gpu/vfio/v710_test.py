#!/usr/bin/env python3
"""v710_test.py [--server SERVER] [--emulate] [--shipped IMAGE] [--image IMAGE]

The GPU container's engine for the Radeon PRO V710 (scripts/gpu/vfio.sh amd-v710), without the card:

  refused    what has not run on a card does not start, before the card is touched: every model file but Qwen3-4B
             (Q4_K_M, Q8_0) and Qwen3-8B (Q4_K_M): exit 78, the last line says why, and
             (--server, build/server/server) the Go server stops with it
  taken      files with those three's shapes go on to the card, in both modes, and without one the engine says what is missing
  processes  the driver's two (gpu/vfio/amd/kfd_shim.asm, shim_fork), with build/gpu/v710/fork_test in place of the
             engine: the one that waits to give the card back passes the other's exit on, ends it on SIGTERM and SIGINT, and
             does not leave it behind when it is killed itself
  emulated   (--emulate) build/gpu/v710/tie-gpu-emu, the same program with the wave32 emulator in place of the
             driver (gpu/bm/kernels/gfx11/tests/hw/cosim.py): the greedy tokens are the CPU engine's (build/asm-llm),
             and so are those picked on the host, with logprobs and a bias and with a program for tools
             (scripts/jgram_ref.py says what that allows)
  shipped    (--shipped, an image as scripts/gpu/container.sh amd-v710 makes it) its files and no other, AMD's firmware
             and licence byte for byte as pinned (gpu/firmware.pins), and what the container says without a card
  image      (--image, an image with that program, scripts/gpu/container.sh amd-v710) the container answers chat
             requests, read-only and without a capability, with the tokens the CPU engine's logits give

On the emulator the LM head computes its first HEAD_ROWS rows alone (the others stay 0), so the CPU engine's
logits are cut there too before the largest is taken. make test-gpu-v710 builds what it needs. Models: small ones
with random weights (aarch64/tests/gen_gguf.py), their headers changed where a shape has to be a real one's.
Needs python3 with numpy.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
B = os.path.join(ROOT, "build")
GPU, EMU, CPU = (os.path.join(B, x) for x in ("gpu/v710/tie-gpu", "gpu/v710/tie-gpu-emu", "asm-llm"))
MIX = os.path.join(B, "gguf", "synth-g4-mix.gguf")
SMALL = os.path.join(B, "gpu", "v710", "emulated.gguf")
COSIM = [sys.executable, os.path.join(ROOT, "gpu", "bm", "kernels", "gfx11", "tests", "hw", "cosim.py")]
sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
sys.path.insert(1, os.path.join(ROOT, "scripts"))
import gen_gguf as g  # noqa: E402
import jgram_ref as J  # noqa: E402

REFUSED = 78
GROUPS = 300                    # above every launch of the layers; the head's rows a group: 32
HEAD_ROWS = GROUPS * 32
YARN = (("qwen3.rope.scaling.type", g.STR, b"yarn"), ("qwen3.rope.scaling.factor", g.F32, 4.0), ("qwen3.rope.scaling.original_context_length", g.U32, 512))
READY, TOKEN, DONE, LOGPROBS, CALL = 0x81, 0x82, 0x83, 0x86, 0x8A
SEED = 20                       # of the emulated model: its answers are tokens with text, another for each of ASK
ASK = ("Hi", "Name three rivers.")


def model(shape, quant, layers=36, extra=(), seed=3):
    """a small file that says it has these layers and this width (0: it says what it has)"""
    says = {"qwen3.block_count": layers, "qwen3.embedding_length": shape} if shape else {}
    kv = g.kv
    g.kv = lambda key, t, v: kv(key, t, says.get(key, v))
    proj = ("attn_k.weight", "attn_q.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
    types = {"q8_0": {}, "q4_k_m": dict({p: g.T_Q4_K for p in proj}, **{"token_embd.weight": g.T_Q6_K}),
             "q4_k_m, by layer": dict({p: g.T_Q4_K for p in proj}, **{k: g.T_Q6_K for k in ("token_embd.weight", "blk.0.attn_v.weight", "blk.0.ffn_down.weight")}),
             "mixed": {"ffn_down.weight": g.T_Q4_K}, "q5_k": {p: g.T_Q5_K for p in proj}}[quant]
    try:
        tpl = open(os.path.join(g.HERE, "qwen3_chat_template.jinja"), "rb").read()
        return g.build(np.random.default_rng(seed), tpl, shape=(256, 512, 2, 2, 1, 128), mtypes=types, extra_keys=extra)[0]
    finally:
        g.kv = kv


def cpu_logits(ids, cwd):
    """the CPU engine's first HEAD_ROWS logits after ids in exact mode"""
    out = os.path.join(cwd, "cpu.f32")
    r = subprocess.run([CPU, "-m", SMALL, "--tokens", ",".join(map(str, ids)), "-n", "1", "--exact", "--dump-logits", out, "-t", "2"],
                       capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise SystemExit("the CPU engine: " + r.stderr[-400:])
    x = np.fromfile(out, np.float32)[:HEAD_ROWS]
    assert x.max() > 0
    return x


def cpu_token(ids, cwd):
    """the CPU engine's token after ids: the largest of them"""
    return int(cpu_logits(ids, cwd).argmax())


def cpu_chat(text, cwd):
    """(prompt tokens, the token as text) of a chat turn on the CPU engine, by its first HEAD_ROWS logits"""
    out = os.path.join(cwd, "chat.f32")
    r = subprocess.run([CPU, "-m", SMALL, "-p", text, "-n", "1", "--exact", "--dump-logits", out, "--print-tokens", "-t", "2"],
                       capture_output=True, text=True, errors="replace")
    m = re.search(r"PROMPT_TOKENS\D*([\d, ]+)", r.stderr)
    if r.returncode or not m:
        raise SystemExit("the CPU engine: " + r.stderr[-400:])
    tokens, _, _ = g.vocabulary(np.random.default_rng(SEED))
    byte = {c.decode(): b for b, c in g.b2u().items()}
    t = tokens[int(np.fromfile(out, np.float32)[:HEAD_ROWS].argmax())].decode()
    return len(m[1].strip(", ").split(",")), t if t.startswith("[PAD") else bytes(byte[c] for c in t).decode(errors="replace")


def frames(p, until):
    """the frames of a worker's stdout up to the first of type until, or its end"""
    out = []
    while not out or out[-1][0] != until:
        h = p.stdout.read(8)
        if len(h) < 8:
            break
        n, _, t = struct.unpack_from("<IBB", h)
        out.append((t, p.stdout.read(n)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", type=os.path.abspath)
    ap.add_argument("--emulate", action="store_true")
    ap.add_argument("--shipped")
    ap.add_argument("--image")
    ap.add_argument("--write-models", action="store_true", help="write build/gpu/v710/emulated.gguf and shape-4b.gguf (Qwen3-4B Q4_K_M's shape), and nothing else")
    a = ap.parse_args()
    if a.write_models:
        for path, blob in ((SMALL, model(0, "q4_k_m, by layer", seed=SEED)), (os.path.join(os.path.dirname(SMALL), "shape-4b.gguf"), model(2560, "q4_k_m"))):
            with open(path, "wb") as f:
                f.write(blob)
        return 0
    bad = 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + info if info else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        def save(name, blob):
            p = os.path.join(td, name)
            with open(p, "wb") as f:
                f.write(blob)
            return p

        def engine(path, mode, env=()):
            r = subprocess.run([GPU, "-m", path, "-c", "auto", "-t", "1", mode, "--worker"], cwd=td, stdin=subprocess.DEVNULL,
                               env=dict(os.environ, TIE_FIRMWARE=td, **dict(env)), capture_output=True, timeout=120)
            return r.returncode, r.stdout, r.stderr.decode(errors="replace").rstrip("\n").split("\n")

        no_model = "this file is another"
        qwen4b = save("4b.gguf", model(2560, "q4_k_m"))
        cases = [("Qwen3-8B Q8_0, exact mode", save("8b8x.gguf", model(4096, "q8_0")), "--exact", no_model),
                 ("Qwen3-8B Q8_0", save("8b8.gguf", model(4096, "q8_0")), "--fast", no_model),
                 ("Qwen3-0.6B Q8_0", save("06b.gguf", model(1024, "q8_0", layers=28)), "--fast", no_model),
                 ("Qwen3-4B with Q4_K and Q8_0 matrices", save("mixed.gguf", model(2560, "mixed")), "--fast", no_model),
                 ("Qwen3-4B Q5_K", save("q5.gguf", model(2560, "q5_k")), "--fast", no_model),
                 ("Qwen3-4B with a stretched context", save("yarn.gguf", model(2560, "q4_k_m", extra=YARN)), "--fast", no_model),
                 ("synth-g4-mix", MIX, "--fast", no_model),
                 ("Qwen3.5", os.path.join(B, "gguf", "synth-q1.gguf"), "--fast", no_model),
                 ("Granite", os.path.join(B, "gguf", "synth-gr1.gguf"), "--fast", no_model)]
        for what, path, mode, why in cases:
            rc, out, log = engine(path, mode)
            check("%s: does not start" % what, rc == REFUSED and why in log[-1] and not out and "vfio" not in "".join(log[2:-1]), "%d: %s" % (rc, log[-1][:160]))
            if a.server:
                env = dict(os.environ, LISTEN="127.0.0.1:0", NO_API_KEY="1", MODEL_PATH=path, ENGINE_PATH=GPU, CTX_LEN="auto", SLOTS="1", WORKERS="1", ENGINE_DEFAULT_MODE="fast")
                if mode == "--exact":
                    env["TIE_EXACT"] = "1"
                r = subprocess.run([a.server], env=env, cwd=td, capture_output=True, text=True, errors="replace", timeout=120)
                check("%s: the server stops" % what, r.returncode == 1 and why in r.stderr.rstrip("\n").split("\n")[-1] and "restarting" not in r.stderr, "%d" % r.returncode)
        nothing = {"TIE_AMDVF_GROUP": os.path.join(td, "no-group")}     # (a runner may have a /dev/vfio/vfio)
        for what, path in (("Qwen3-4B Q4_K_M", qwen4b), ("Qwen3-4B Q8_0", save("4b8.gguf", model(2560, "q8_0"))),
                           ("Qwen3-8B Q4_K_M", save("8b.gguf", model(4096, "q4_k_m")))):
            for mode in ("--fast", "--exact"):
                rc, out, log = engine(path, mode, nothing)
                check("%s, %s mode: goes on to the card, and says what is missing" % (what, mode[2:]),
                      rc not in (0, REFUSED) and not out and any("vfio: cannot open" in x for x in log) and any("did not start" in x for x in log), "%d: %s" % (rc, log[-1][:120]))

        def alive(pid):
            try:
                with open("/proc/%d/stat" % pid) as f:
                    return f.read().rsplit(")", 1)[1].split()[0] != "Z"
            except OSError:
                return False
        for case, sig, want in (("x", 0, 7), ("c", 0, 128 + signal.SIGILL), ("s", signal.SIGTERM, 128 + signal.SIGTERM),
                                ("s", signal.SIGINT, 128 + signal.SIGTERM), ("s", signal.SIGKILL, -signal.SIGKILL)):
            p = subprocess.Popen([os.path.join(B, "gpu", "v710", "fork_test"), case], stdout=subprocess.PIPE)
            child = struct.unpack("<I", p.stdout.read(4))[0]
            if sig:
                p.send_signal(sig)
            rc = p.wait(timeout=10)
            for _ in range(50):
                if not alive(child):
                    break
                time.sleep(0.1)
            check("processes: %s: status %d, nothing left behind" % ({"x": "the engine exits 7", "c": "the engine crashes"}.get(case) or signal.Signals(sig).name, want),
                  child != p.pid and rc == want and not alive(child), "%d" % rc)

        if a.emulate:
            ids = [(i * 7919 + 1013) % 150000 + 300 for i in range(9)]
            generate = lambda flags, n, top, more: struct.pack("<IIffQII", 1 | 4 | flags, n, 0.0, 1.0, 1, 1, top) + struct.pack("<II%dI" % len(ids), 1, len(ids), *ids) + more
            tokens, _, _ = g.vocabulary(np.random.default_rng(SEED))
            byte = {c.decode(): b for b, c in g.b2u().items()}
            texts = [t if t.startswith((b"[PAD", b"<|")) else bytes(byte[c] for c in t.decode()) for t in tokens]
            # a call of one function: f({})
            program = J.pack_program([(0, [(b"f(", 1, 0, 1)], []), (0, [(b")", 2, None, 0)], []), (J.ENDS, [], [])], [(b'{"type":"object"}', 0)])
            first = cpu_logits(ids, td)
            second = int(np.argsort(-first, kind="stable")[1])
            asked = [generate(0, 2, 0, b""), generate(8 | 16, 2, 3, struct.pack("<IIfIf", 2, second, 50.0, int(first.argmax()), -50.0)),
                     generate(32, 6, 0, struct.pack("<II", 3, len(program)) + program)]
            answers = []
            with open(os.path.join(td, "emu.log"), "w+b") as log:
                p = subprocess.Popen(COSIM + ["--max-groups", str(GROUPS), "--", EMU, "-m", SMALL, "-c", "64", "-t", "1", "--exact", "--worker"], cwd=td,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
                for f in asked:
                    p.stdin.write(struct.pack("<IBBH", len(f), 1, 1, 0) + f)
                    p.stdin.flush()
                    answers.append(frames(p, DONE))
                p.stdin.close()                         # its end, once the answer is there
                rc = p.wait()
                log.seek(0)
                said = log.read().decode(errors="replace")
            picked = lambda out: [struct.unpack_from("<I", b)[0] for t, b in out if t == TOKEN]
            out = answers[0]
            got, t = picked(out), [x for x, _ in out]
            want = [cpu_token(ids, td)]
            want.append(cpu_token(ids + want, td))
            check("on the emulator: two greedy tokens in exact mode are the CPU engine's", rc == 0 and t[:1] == [READY] and t[-1:] == [DONE] and got == want,
                  "%s, CPU %s%s" % (got, want, "" if got == want else "\n" + said[-1000:]))
            got, want = [], []                          # each token, its ln p, and the three most likely ids
            for t, b in answers[1]:
                if t == LOGPROBS:
                    n, at = struct.unpack_from("<I", b, 8)[0], 16
                    lp, top = struct.unpack_from("<d", b)[0], []
                    for _ in range(n):
                        top.append(struct.unpack_from("<I", b, at)[0])
                        at += 16 + struct.unpack_from("<I", b, at + 4)[0]
                    got.append((round(lp, 3), top))
            for k in range(2):
                x = np.zeros(len(tokens))
                x[:HEAD_ROWS] = cpu_logits(ids + [w[1][0] for w in want], td)
                x[second] += 50
                x[first.argmax()] -= 50
                top = [int(i) for i in np.argsort(-x, kind="stable")[:3]]
                want.append((round(float(x[top[0]] - x.max() - np.log(np.exp(x - x.max()).sum())), 3), top))
            near = len(got) == 2 and all(a[1] == b[1] and abs(a[0] - b[0]) < 0.01 for a, b in zip(got, want))
            check("on the emulator: logprobs with a bias", near and picked(answers[1]) == [w[1][0] for w in want], "%s, CPU %s" % (got, want))
            m, want = J.Matcher(J.compile_tools(program, texts)), []
            voc = J.Vocab(texts, len(texts), 151645, 151643)
            while len(want) < 6:
                x = np.zeros(len(tokens))
                x[:HEAD_ROWS] = cpu_logits(ids + want, td)
                k = next(int(i) for i in np.argsort(-x, kind="stable") if J.check_token(m, voc, int(i)))
                if k in voc.eos:
                    break
                J.accept_token(m, voc, k)
                want.append(k)
            got = picked(answers[2])
            check("on the emulator: a call, the tokens that the CPU engine's logits and the grammar give", got == want and CALL in [t for t, _ in answers[2]],
                  "%r" % b"".join(texts[i] for i in got) if got == want else "%s, CPU %s" % (got, want))

        if a.shipped:
            box = subprocess.run(["docker", "create", a.shipped], capture_output=True, text=True, check=True).stdout.strip()
            tar = os.path.join(td, "image.tar")
            subprocess.run(["docker", "export", "-o", tar, box], check=True)
            subprocess.run(["docker", "rm", box], check=True, capture_output=True)
            with tarfile.open(tar) as t:
                has = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile() and not m.name.startswith("model/")}
                names = {m.name for m in t.getmembers() if m.isfile()}
                closed = [m.name for m in t.getmembers() if m.name.split("/")[0] in ("firmware", "model", "licenses") and (~m.mode & 0o555 if m.isdir() else ~m.mode & 0o444)]
            pins = {}
            with open(os.path.join(ROOT, "gpu", "firmware.pins")) as f:
                for w in map(str.split, f):
                    if w[:1] == ["amd-file"]:
                        pins["firmware/" + os.path.basename(w[1])] = w[3]
            fw = {n: hashlib.sha256(b).hexdigest() for n, b in has.items() if n.startswith("firmware/")}
            check("the image has AMD's five firmware files and the licence, as pinned, and no other", fw == pins and len(pins) == 6, " ".join(sorted(fw)))
            check("    every directory can be entered and every file read without a capability", not closed, " ".join(closed))
            check("    the licence is in /licenses too, and the notice names it", hashlib.sha256(has.get("licenses/AMD-FIRMWARE.TXT", b"")).hexdigest()
                  == pins["firmware/LICENSE.amdgpu"] and b"AMD-FIRMWARE.TXT" in has["licenses/NOTICE.TXT"] and b"@" not in has["licenses/NOTICE.TXT"])
            # (docker adds etc/hosts and the like to an export)
            rest = {n for n in names if not n.startswith(("firmware/", "licenses/", "etc/", "dev/")) and n != ".dockerenv"}
            check("    beside them the server, the engine and the model alone", rest == {"server", "tie-gpu", "model/model.gguf", "model/model.gguf.crc"}, " ".join(sorted(rest)))
            with open(GPU, "rb") as f:
                check("    its engine is the program tested here", has.get("tie-gpu") == f.read())
            lock = ["--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "2g"]
            for mode in ("fast", "exact"):
                box = subprocess.run(["docker", "run", "-d", "-e", "NO_API_KEY=1"] + lock + (["-e", "TIE_EXACT=1"] if mode == "exact" else []) + [a.shipped],
                                     capture_output=True, text=True, check=True).stdout.strip()
                said = ""
                for _ in range(60):
                    said = subprocess.run(["docker", "logs", box], capture_output=True, text=True).stderr
                    if "did not start" in said:
                        break
                    time.sleep(1)
                subprocess.run(["docker", "rm", "-f", box], capture_output=True)
                check("    %s mode, without a card: it says what is missing" % mode, "cannot open /dev/vfio/vfio" in said and "did not start" in said and mode + " mode" in said,
                      "" if "did not start" in said else said[-800:])

        if a.image:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            name = "tie-v710-test-%d" % os.getpid()
            fifos = os.path.join(td, "fifos")           # the emulator's end of the "card"
            os.mkdir(fifos)
            log = open(os.path.join(td, "log"), "w+b")
            p = subprocess.Popen(COSIM + ["--max-groups", str(GROUPS), "--", "docker", "run", "--rm", "--name", name, "--memory", "4g", "--read-only", "--cap-drop", "ALL",
                                          "--security-opt", "no-new-privileges", "-p", "127.0.0.1:%d:8080" % port, "-e", "NO_API_KEY=1", "-e", "CTX_LEN=64", "-e", "ENGINE_STARTUP_TIMEOUT=20m",
                                          "-v", fifos + ":/card", "-w", "/card", a.image], cwd=fifos, stdout=log, stderr=log, umask=0)
            url, got = "http://127.0.0.1:%d" % port, []
            try:
                t0 = time.time()
                while p.poll() is None and time.time() - t0 < 1500:
                    try:
                        urllib.request.urlopen(url + "/readyz", timeout=5).close()
                        break
                    except OSError:
                        time.sleep(1)
                got = []
                for text in ASK:
                    body = json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": 1, "temperature": 0}).encode()
                    try:
                        with urllib.request.urlopen(url + "/v1/chat/completions", data=body, timeout=900) as r:
                            d = json.loads(r.read())
                            got.append((d["usage"]["prompt_tokens"], d["choices"][0]["message"]["content"]))
                    except (OSError, urllib.error.HTTPError) as e:
                        got.append("%s %s" % (e, getattr(e, "read", lambda: b"")()))
            finally:
                subprocess.run(["docker", "stop", name], capture_output=True)
                p.wait()
            log.seek(0)
            said = log.read().decode(errors="replace")
            want = [cpu_chat(text, td) for text in ASK]
            check("the container answers chat requests on the emulator, as the CPU engine does", got == want, "%s, CPU %s%s" % (got, want, "" if got == want else "\n" + said[-1500:]))
            check("    fast mode, the gfx11 kernels, one engine from start to end", "fast mode" in said and "kernel pack gfx11" in said and "restarting" not in said)
    print("v710_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
