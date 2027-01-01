#!/usr/bin/env python3
"""ctx_test.py --efi BOOTX64.EFI --gpu TIE_GPU --server SERVER [--mem 4G]

ctx_len= in the LLM.CFG of the no-OS GPU image is the container's TIE_CTX_LEN: under QEMU, without a GPU (scripts/gpu/bm.sh null,
null_linux.sh), the image beside the Go server in front of the container's engine, each with the same number and as much
free card memory (the null family's, changed in copies of both programs):

  context   both have the same one: as many tokens as asked for, the model file's own, or as many as fit; without ctx_len=,
            with ctx_len=0 and with ctx_len=auto the image has the one that it takes by itself
  said      the console says so when there are fewer than asked for, and nothing about it otherwise
  receipts  settings.context is the context that there is, and in exact mode the receipts are the same bytes
  unclear   ctx_len=8k is no number: the console names the line, and nothing is served, as the server stops with TIE_CTX_LEN=8k
  chosen    log-probabilities, logit_bias, a schema and functions, streamed and not, and /v1/decide: the same answers
  full      a prompt that doesn't fit is refused by both, an answer ends when the context is full

The models are small ones with random weights, written here, one of them for upstream's Qwen3.5 engine, which sizes its
own context.  scripts/gpu/test_receipt.sh ctx runs it.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("aarch64/baremetal/tests", "tests/exact/gpu", "aarch64/tests")]
import bm_test  # noqa: E402
import gen_fam_gguf  # noqa: E402

CREATED = re.compile(rb'"created":[0-9]+')
U = bm_test.U


def with_memory(program, mib, out):
    """a copy of a program of the null family, whose card has mib MiB free"""
    with open(program, "rb") as f:
        b = f.read()
    at = b.index(b"NULLVRAM") + 8
    with open(out, "wb") as f:
        f.write(b[:at] + struct.pack("<Q", mib << 20) + b[at + 8:])
    os.chmod(out, 0o755)
    return out


def ask(port, body):
    """-> status, the error's code, the receipt without its date, its settings.context, the completion's tokens"""
    st, _, data = bm_test.post(port, "/v1/chat/completions", body)
    j = json.loads(data)
    if st != 200:
        return st, j["error"].get("code"), None, None, None
    m = re.search(rb'"receipt":(\{.*?"created":[0-9]+\})', data)
    return st, None, m and CREATED.sub(b"", m.group(1)), m and j["receipt"]["settings"]["context"], j["usage"]["completion_tokens"]


def context(port):
    return json.loads(bm_test.post(port, "/v1/models", None, method="GET")[2])["data"][0]["context_length"]


def serving(m, seconds):
    """the console once the image serves (Machine.wait_for takes a line of upstream's engine, "*** ... READY", for a fault)"""
    end = time.time() + seconds
    while b"http: listening" not in m.serial():
        if m.proc.poll() is not None or time.time() > end:
            raise RuntimeError("the image doesn't serve:\n" + m.serial().decode("latin1")[-2000:])
        time.sleep(0.1)
    return m.serial().decode("latin1").replace("\r", "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--efi", required=True)
    p.add_argument("--gpu", required=True, type=os.path.abspath)
    p.add_argument("--server", required=True, type=os.path.abspath)
    p.add_argument("--mem", default="4G")
    p.add_argument("--qemu", default="qemu-system-x86_64")
    p.add_argument("--fw", default="/usr/share/OVMF/OVMF_CODE_4M.fd")
    p.add_argument("--timeout", type=int, default=400)
    p.add_argument("--tie-crc", default=None)
    a = p.parse_args()
    a.arch, bad = "x86", 0

    def check(what, ok, info=""):
        nonlocal bad
        bad += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "  " + str(info) if info != "" else ""), flush=True)

    with tempfile.TemporaryDirectory() as td:
        def path(name, b=None):
            p = os.path.join(td, name)
            if b is not None:
                with open(p, "wb") as f:
                    f.write(b)
            return p
        b = gen_fam_gguf.build(np.random.default_rng(7), arch="llama", heads=4, kv_heads=1)
        q = b.index(b".context_length") + len(b".context_length") + 4
        long = path("long.gguf", b[:q] + struct.pack("<I", 262144) + b[q + 4:])
        g = gen_fam_gguf.g                              # (as refuse_test.py: upstream's engine takes it)
        kinds = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate", "ssm_out")
        with open(os.path.join(g.HERE, "qwen35_chat_template.jinja"), "rb") as f:
            b = g.build35(np.random.default_rng(1), f.read(), shape=(256, 512, 2, 2, 1, 256), rot=64, ab=g.T_F32,
                          mtypes=dict({n + ".weight": g.T_Q4_K for n in kinds}, **{"token_embd.weight": g.T_Q6_K}))
        other = path("other.gguf", b)
        own = struct.unpack_from("<I", b, b.index(b".context_length") + 19)[0]
        path("BUILD.JSON", json.dumps({"engine": {"version": "1.2.3", "revision": "abc"}}).encode())
        fits = ", the most that fits into the GPU's free memory (%s asked for)\n"
        file_own = "gpu engine: ctx_len=%s: the context is %d, the model file's own\n"
        # (the model, exact mode, MiB free, ctx_len=, the context, 0: fewer than asked for, and what the console says of it)
        cases = [(long, True, 1536, None, None, None), (long, True, 1536, "0", None, None), (long, True, 1536, "auto", None, None),
                 (long, True, 1536, "3001", 3001, None), (long, False, 1536, "3001", 3001, None), (long, True, 1536, "50000", 50000, None),
                 (long, True, 1100, "262144", 0, fits), (long, True, 2800, "300000", 262144, file_own),
                 (other, False, 1536, None, None, None), (other, False, 1536, str(own - 1), own - 1, None),
                 (other, False, 1536, str(own + 1), own, file_own)]
        alone, most = {}, None
        a.efi, efi = with_memory(a.efi, 1536, path("BOOTX64.EFI")), a.efi
        m = bm_test.Machine(a, "mode=server\nmodel_path=model.bin\nport=8080\nctx_len=8k\n", 1, long, net_port=bm_test.free_port())
        try:
            t = m.wait_exit()
            r = subprocess.run([a.server, "--listen", "127.0.0.1:0", "--engine", a.gpu, "--model", long, "-no-api-key"], env=dict(os.environ, TIE_CTX_LEN="8k"), capture_output=True, timeout=60)
            check("ctx_len=8k: unclear", b'error: this line of LLM.CFG is unclear: "ctx_len=8k": digits alone, or auto' in t and b"http: listening" not in t and b"loading model" not in t
                  and r.returncode != 0 and b"8k" in r.stderr, r.stderr.decode().strip()[-100:])
        except RuntimeError as e:
            check("ctx_len=8k: unclear", False, e)
        finally:
            m.close()
            a.efi = efi
        for model, exact, mib, asked, want, line in cases:
            name = "%s, %s, %d MiB free, %s" % (os.path.basename(model), "exact" if exact else "fast", mib, "ctx_len=" + asked if asked else "no ctx_len=")
            crc = path("m.crc")
            bm_test.make_crc(a, model, crc)
            with open(crc, "rb") as f:
                word = f.read()[31:27:-1].hex()
            with open(model, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            mode, bport, gport = "--exact" if exact else "--fast", bm_test.free_port(), bm_test.free_port()
            cfg = ("mode=server\nmodel_path=model.bin\nport=8080\nmodel_name=m\nengine_args=%s\nmodel_sha256=%s\nmodel_crc=%s\nengine_version=1.2.3\nengine_commit=abc\n"
                   % (mode, sha, word)) + ("ctx_len=%s\n" % asked if asked else "")
            a.efi, efi = with_memory(a.efi, mib, path("BOOTX64.EFI")), a.efi
            gpu = with_memory(a.gpu, mib, path("tie-gpu"))
            m = go = None
            try:
                m = bm_test.Machine(a, cfg, 1, model, net_port=bport, crc=crc)
                with open(path("log"), "w+") as log:
                    # (-slots auto as in the NVIDIA container: the image runs one request at a time, and so does the container with a model that no card has shown
                    # with more; four that somebody asks for share the memory, and each gets less)
                    go = subprocess.Popen([a.server, "--listen", "127.0.0.1:%d" % gport, "--engine", gpu, "--model", model, "--model-name", "m", "-no-api-key",
                                           "-ctx", asked if asked and asked != "0" else "auto", "-slots", "auto", "-engine-args", mode, "-build-manifest", path("BUILD.JSON")],
                                          stdout=log, stderr=log)
                said = serving(m, a.timeout)
                for _ in range(600):
                    with open(log.name) as f:
                        linux = f.read()
                    if "engine ready" in linux or go.poll() is not None:
                        break
                    time.sleep(0.1)
                here, there = context(bport), context(gport)
                if (model, mib, asked) == (long, 1100, "262144"):
                    most = here
                if asked in (None, "0", "auto"):
                    want = alone.setdefault((model, exact, mib), here)
                check(name + ": the container's context", here == there and (here == want if want else 2048 <= here < int(asked)), "%d, %d" % (here, there))
                about = [x + "\n" for x in said.split("\n") if "gpu engine: ctx_len=" in x or " asked for)" in x]
                end = line and (line % ((asked, here) if line is file_own else asked))
                check(name + ": said", any(x.endswith(end) for x in about) if line else not about, "".join(about).strip())
                check(name + ": the console's own line", ", context %d," % here in said)
                body = {"messages": [U("hello world")], "max_tokens": 8, "seed": 3}
                asks = [("an answer", dict(body, receipt=True) if exact else body)]
                if asked == "3001":
                    asks += [("until the context is full", dict(asks[0][1], max_tokens=8192)), ("a prompt that doesn't fit", dict(body, messages=[U("hello " * 3100)]))]
                for what, q in asks:
                    x, y = ask(bport, q), ask(gport, q)
                    good = x == y and (x[0] == 400 if "fit" in what else x[0] == 200) and (x[3] == here if exact and x[0] == 200 else x[2] is None)
                    check("%s: %s" % (name, what), good, "%s, %s" % (x[1] or "%d tokens" % x[4], "receipt: context %s" % x[3] if x[2] else "no receipt"))
                    if not good:
                        print("  image  %r\n  server %r" % (x, y))
                # what the host's own code chooses from the logits: the same answers, numbers and all
                asks = [("logprobs", dict(body, logprobs=True, top_logprobs=5)), ("logit_bias", dict(body, logit_bias={"40": 100, "41": 99.5}, logprobs=True)),
                        ("a schema and both", dict(body, logprobs=True, top_logprobs=2, logit_bias={"40": 5}, response_format={"type": "json_object"}))]
                asks += [(n, dict(q, seed=3)) for n, q in bm_test.CHAT_REQUESTS if n.startswith("tools") and "think" not in q]
                for what, q in asks if asked == "3001" else ():
                    for stream in (False, True):
                        q["stream"] = stream
                        x, y = (bm_test.digest(*bm_test.post(port, "/v1/chat/completions", q), stream) for port in (bport, gport))
                        for z in y:                 # the container keeps prompts, and says how much of one it had
                            if isinstance(z, dict):
                                z.pop("prompt_tokens_details", None)
                        check("%s: %s%s" % (name, what, ", stream" if stream else ""), x == y and x[0] == (400 if "twice" in what else 200), "" if x == y else "\n  image  %r\n  server %r" % (x, y))
                for what, qs in (("one question", [{"type": "bool", "prompt": "Good?"}]), ("three questions", [{"type": "bool"}, {"options": ["a", "b c", "<d>"]}, {"id": "x", "options": ["1", "2"]}]),
                                 ("an option twice", [{"options": ["a", "a"]}])) if asked == "3001" else ():
                    q = {"messages": [{"role": "system", "content": "Be brief."}, U("hello world")], "questions": qs, "receipt": exact}
                    x, y = (bm_test.post(port, "/v1/decide", q) for port in (bport, gport))
                    good = x[0] == y[0] == (400 if "twice" in what else 200) and bm_test.DECIDE_OWN.sub(b"", x[2]) == bm_test.DECIDE_OWN.sub(b"", y[2])
                    check("%s: /v1/decide, %s" % (name, what), good, "" if good else "\n  image  %r\n  server %r" % (x[2], y[2]))
            except (RuntimeError, OSError) as e:
                check(name, False, e)
            finally:
                a.efi = efi
                if m:
                    m.close()
                if go:
                    go.terminate()
                    go.wait()
        # four requests at a time that somebody asks for, and no kernel for several with a file of this shape: the one that is left has the whole memory
        gpu, port = with_memory(a.gpu, 1100, path("tie-gpu")), bm_test.free_port()
        with open(path("log"), "w+") as log:
            go = subprocess.Popen([a.server, "--listen", "127.0.0.1:%d" % port, "--engine", gpu, "--model", long, "--model-name", "m", "-no-api-key", "-ctx", "262144",
                                   "-slots", "4", "-engine-args", "--exact"], stdout=log, stderr=log)
            for _ in range(600):
                with open(log.name) as f:
                    linux = f.read()
                if "engine ready" in linux or go.poll() is not None:
                    break
                time.sleep(0.1)
        try:
            got = context(port)
        except OSError as e:
            got = e
        go.terminate()
        go.wait()
        check("four requests asked for, no kernels but for one: its context", got == most, "%s, alone %s" % (got, most))
        check("four requests asked for, no kernels but for one: said", "no kernel for so many requests" in linux and linux.count("starting again with --slots 1:") == 1)
    print("ctx_test: %s" % ("%d FAILED" % bad if bad else "all passed"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
