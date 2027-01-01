#!/usr/bin/env python3
"""long_text_test.py --efi IMAGE --linux ENGINE [bm_test.py's options] -- a long text through an image without an operating system.

A small SentencePiece file whose vocabulary has runs of 1, 2, 4 .. 1,024 spaces: a message with 200,000 of them is few tokens.  The
image answers it as the Go front end with the Linux engine does (text and usage); 200,000 letters, a token each, don't fit the
context: refused alike, and the next request is answered.  With a context of 131,072 a request has 2 MiB: ten such ones after each
other (there are fewer buffers for them than that), one of more, one without the token's right; a conversation of 3,001 messages,
with and without functions; an answer of 9,000 tokens.
"""
import argparse
import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "tests")]
import bm_test  # noqa: E402
import spm_test  # noqa: E402

CHARS, CTX = 200000, 131072


def model(path, gpu):
    if gpu:                                     # (a shape that the cards' kernels take: heads of 128)
        spm_test.DIM, spm_test.FF, spm_test.HEADS, spm_test.KV_HEADS, spm_test.HEAD_DIM = 512, 512, 4, 2, 128
    tokens, scores, types = spm_test.made_vocab(np.random.default_rng(3))
    more = [("▁" * (1 << k)).encode() for k in range(2, 11)]
    more += [("☄%d" % i).encode() for i in range(64 - len(more))]     # (the vocabulary's length stays a multiple of 64)
    tokens, scores, types = tokens + more, scores + [float(10 * len(t.decode())) for t in more], types + [1] * len(more)
    b = spm_test.build((tokens, scores, types, spm_test.MISTRAL_TEMPLATE.encode(), 1, 2, True), np.random.default_rng(4))
    k = b"llama.context_length" + struct.pack("<I", 4)
    assert b.count(k + struct.pack("<I", 8192)) == 1
    with open(path, "wb") as f:
        f.write(b.replace(k + struct.pack("<I", 8192), k + struct.pack("<I", CTX)))


def turns(n):
    """a conversation of n messages, the last one the user's"""
    return [{"role": ("user", "assistant")[i % 2], "content": "ab"[i % 2]} for i in range(n)]


def held(port):
    """What is wrong when a client holds the buffers for large requests: it gets as many of the eight as its share of the connections is (tcp_peer_conns=16
    of 32), so four are left for others; the rest is refused at once, small requests go on, and what it held is free again when it goes."""
    body, wrong, socks = json.dumps({"messages": [bm_test.U("What" + " " * 1500000 + "is this?")], "max_tokens": 1, "temperature": 0}).encode(), [], []
    for _ in range(8):
        s = socket.create_connection(("127.0.0.1", port), 30)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body[:1000])
        socks.append(s)
        time.sleep(0.3)
    time.sleep(2)
    said = []
    for s in socks:
        s.settimeout(0.5)
        try:
            said.append(s.recv(4096)[9:12].decode())
        except OSError:
            said.append("")
    if said != [""] * 4 + ["503"] * 4:
        wrong.append("eight large requests that don't come were told %s" % said)
    if bm_test.post(port, "/v1/chat/completions", {"messages": [bm_test.U("hello")], "max_tokens": 1}, timeout=60)[0] != 200:
        wrong.append("a small request beside them isn't answered")
    for s in socks:
        s.close()
    time.sleep(2)
    if bm_test.post(port, "/v1/chat/completions", body, timeout=600)[0] != 200:
        wrong.append("their buffers aren't free again")
    return wrong


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--efi", required=True)
    ap.add_argument("--linux", required=True)
    ap.add_argument("--run")
    ap.add_argument("--qemu")
    ap.add_argument("--smp", type=int, default=2)
    ap.add_argument("--mem", default="2G")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--go-server", default="build/server/server")
    ap.add_argument("--fast", action="store_true", help="a GPU image: the Linux engine in fast mode, too, and a model of a shape that the cards' kernels take")
    bm_test.add_arch_args(ap)
    args = ap.parse_args()
    bm_test.fix_arch_args(args)
    tmp, fails, go = tempfile.mkdtemp(prefix="long-text-"), 0, None
    path = os.path.join(tmp, "spaces.gguf")
    model(path, args.fast)
    bport, gport = bm_test.free_port(), bm_test.free_port()
    m = bm_test.Machine(args, "mode=server\nmodel_path=model.bin\nthreads=%d\nport=8080\nmodel_name=qwen3\ntcp_peer_conns=16\nctx_len=%d\n" % (args.smp, CTX), args.smp, path, "virt", net_port=bport)
    try:
        m.wait_for(b"http: listening")
        go = bm_test.start_go(args, path, args.smp, gport, ("--ctx", str(CTX)))
        ask, tool = lambda t: [bm_test.U(t)], {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}
        cases = [("%d spaces" % CHARS, ask("What" + " " * CHARS + "is the capital of France?"), 200, {}),
                 ("%d letters, more tokens than the context" % CHARS, ask("Z" * CHARS), 400, {}), ("the next one", ask("hello world"), 200, {})]
        cases += [("1,900,000 spaces, %d" % i, ask("What" + " " * 1900000 + "is %d?" % i), 200, {}) for i in range(10)]
        cases += [("2,200,000 spaces", ask(" " * 2200000), 413, {}), ("3,001 messages", turns(3001), 200, {}),
                  ("40,001 messages, more than the context", turns(40001), 400, {}),
                  ("3,001 messages and a function", turns(3001), 200, {"tools": [tool], "tool_choice": "none"}),
                  ("an answer of 9,000 tokens", ask("hello"), 200, {"max_tokens": 9000, "logit_bias": {"2": -100}}), ("the next one", ask("hello world"), 200, {})]
        for what, msgs, status, more in cases:
            body = {"messages": msgs, "max_tokens": 8, "temperature": 0, **more}
            a, b = (bm_test.post(p, "/v1/chat/completions", body, timeout=args.timeout) for p in (bport, gport))
            # (a refusal has the same status; the image and the server have words of their own for it)
            ok = a[0] == status == b[0] and (status != 200 or bm_test.digest(*a[:3], False) == bm_test.digest(*b[:3], False))
            print("%s  %-55s %d %s" % ("ok  " if ok else "FAIL", what, a[0], json.loads(a[2]).get("usage", "") if ok else (a[2][:300], b[0], b[2][:300])))
            fails += not ok
        wrong = held(bport)
        print("%s  one client's large requests that don't come%s" % ("FAIL" if wrong else "ok  ", "".join("\n      " + w for w in wrong)))
        fails += bool(wrong)
        if b"*** " in m.serial():
            print("FAIL  the machine reported a fault\n" + m.serial().decode("latin1")[-1500:])
            fails += 1
    finally:
        m.close()
        if go:
            go.terminate()
            go.wait()
        shutil.rmtree(tmp)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
